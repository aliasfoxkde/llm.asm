#ifndef LLMA_INKLLING_IQ4_NL_DISPATCH_H
#define LLMA_INKLLING_IQ4_NL_DISPATCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fill exactly row_count * row_bytes bytes for one expert and row interval.
 * Return zero on success; nonzero aborts the projection without writing final
 * output. Calls are made in ascending expert/row order and stay within the
 * caller's max_rows_per_range bound. */
typedef int (*inkling_iq4_nl_expert_range_reader)(void *context,
    int32_t expert_id, uint64_t first_row, uint64_t row_count,
    void *destination, uint64_t destination_capacity);

/* Returns 0 on success and nonzero on invalid input, allocation, reader or
 * operator failure. Output and route counts are updated only after success. */
int inkling_iq4_nl_dispatch_project_ranges(const int32_t *expert_ids,
    uint64_t expert_count, uint64_t selection_count, uint64_t token_count,
    uint64_t input_width, uint64_t output_width,
    uint64_t weight_tensor_byte_size, uint64_t max_rows_per_range,
    inkling_iq4_nl_expert_range_reader read_expert_rows, void *reader_context,
    const float *activations, float *output,
    uint64_t *active_route_count, uint64_t *inactive_route_count);

/* Execute a contiguous IQ4_NL expert tensor [input_width, output_width,
 * expert_count] for token-major activations [token, selection, input_width].
 * Expert ID -1 leaves that route's output slot zero. */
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
                                     uint64_t *inactive_route_count);

#ifdef __cplusplus
}
#endif

#endif
