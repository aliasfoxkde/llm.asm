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

int inkling_iq4_nl_dispatch_project(const int32_t *expert_ids,
                                     uint64_t expert_count,
                                     uint64_t selection_count,
                                     uint64_t token_count,
                                     uint64_t input_width,
                                     uint64_t output_width,
                                     const void *weight_payload,
                                     uint64_t weight_payload_size,
                                     const float *activations,
                                     float *output,
                                     uint64_t *active_route_count,
                                     uint64_t *inactive_route_count) {
    if (!expert_ids || !weight_payload || !activations || !output ||
        !active_route_count || !inactive_route_count || !expert_count ||
        expert_count > INT32_MAX || !selection_count || !token_count ||
        !input_width || input_width % 32 || !output_width) return 1;

    uint64_t slots, input_elements, output_elements, blocks = input_width / 32;
    uint64_t iq4_row_bytes, expert_bytes, expected_weight_bytes, q8_bytes;
    if (!mul_u64(selection_count, token_count, &slots) ||
        !mul_u64(slots, input_width, &input_elements) ||
        !mul_u64(slots, output_width, &output_elements) ||
        !mul_u64(blocks, INKLING_IQ4_NL_BLOCK_BYTES, &iq4_row_bytes) ||
        !mul_u64(output_width, iq4_row_bytes, &expert_bytes) ||
        !mul_u64(expert_count, expert_bytes, &expected_weight_bytes) ||
        expected_weight_bytes != weight_payload_size || expected_weight_bytes > SIZE_MAX ||
        !mul_u64(blocks, INKLING_Q8_0_BLOCK_BYTES, &q8_bytes) ||
        input_elements > SIZE_MAX / sizeof(float) ||
        output_elements > SIZE_MAX / sizeof(float) ||
        q8_bytes > SIZE_MAX || output_width > SIZE_MAX / sizeof(float) ||
        slots > SIZE_MAX / sizeof(inkling_moe_route)) return 1;

    uint64_t *group_offsets = calloc((size_t)expert_count + 1, sizeof(uint64_t));
    inkling_moe_route *routes = calloc((size_t)slots, sizeof(*routes));
    uint8_t *q8 = malloc((size_t)q8_bytes);
    float *grouped_output = malloc((size_t)output_elements * sizeof(float));
    if (!group_offsets || !routes || !q8 || !grouped_output) {
        free(group_offsets); free(routes); free(q8); free(grouped_output);
        return 2;
    }

    uint64_t active = 0, inactive = 0;
    int status = inkling_moe_build_dispatch(expert_ids, expert_count, selection_count,
        token_count, output_width, routes, slots, group_offsets, expert_count + 1,
        &active, &inactive);
    if (status) goto cleanup;

    for (uint64_t i = 0; i < active; ++i) {
        const inkling_moe_route *route = &routes[i];
        const float *activation = activations + route->output_slot * input_width;
        status = inkling_iq4_nl_quantize_q8_0(activation, input_width, q8, q8_bytes);
        if (status) goto cleanup;

        const uint8_t *expert_rows = (const uint8_t *)weight_payload +
                                     (uint64_t)route->expert_id * expert_bytes;
        inkling_iq4_nl_tensor_range view = {
            INKLING_GGML_TYPE_IQ4_NL, 2, {input_width, output_width},
            expert_bytes, 0, output_width, expert_bytes, expert_rows
        };
        status = inkling_iq4_nl_project_range(&view, q8, blocks,
            grouped_output + i * output_width);
        if (status) goto cleanup;
    }

    status = inkling_moe_scatter_outputs(routes, active, grouped_output,
        selection_count, token_count, output_width, output);
    if (!status) {
        *active_route_count = active;
        *inactive_route_count = inactive;
    }

cleanup:
    free(grouped_output);
    free(q8);
    free(routes);
    free(group_offsets);
    return status ? 3 : 0;
}
