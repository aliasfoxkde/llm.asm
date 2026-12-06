#ifndef LLMA_INKLLING_IQ3_XXS_Q8_K_RUNTIME_H
#define LLMA_INKLLING_IQ3_XXS_Q8_K_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    INKLING_GGML_TYPE_IQ3_XXS = 18,
    INKLING_IQ3_XXS_BLOCK_BYTES = 98,
    INKLING_Q8_K_BLOCK_BYTES = 292
};

/* Baseline-safe scalar dot product for one IQ3_XXS row and packed Q8_K input. */
int inkling_iq3_xxs_q8_k_row_dot(const void *iq3_row, const void *q8_blocks,
                                  uint64_t block_count, float *output);

/* Project a bounded GGUF-order [input width, output rows] IQ3_XXS row range.
 * The caller must validate container/model identity before creating this view.
 */
typedef struct {
    uint32_t ggml_type_id;
    uint32_t rank;
    uint64_t dimensions[2];
    uint64_t tensor_byte_size;
    uint64_t first_row;
    uint64_t row_count;
    uint64_t payload_byte_size;
    const void *row_payload;
} inkling_iq3_xxs_tensor_range;

int inkling_iq3_xxs_project_range(const inkling_iq3_xxs_tensor_range *view,
                                   const void *q8_blocks,
                                   uint64_t q8_block_count, float *output);

typedef struct {
    uint32_t ggml_type_id;
    uint32_t rank;
    uint64_t dimensions[3]; /* GGUF order: input width, output rows, experts */
    uint64_t tensor_byte_size;
    uint64_t payload_byte_size;
    const void *weight_payload;
} inkling_iq3_xxs_indexed_tensor;

/* Project selected expert rows for token-major IDs and packed activations.
 * Output layout follows GGML [output rows, top_k, tokens]: token-major,
 * route-major, then output row. Capacities are exact byte/element counts.
 */
int inkling_iq3_xxs_project_indexed(
    const inkling_iq3_xxs_indexed_tensor *view, const void *q8_activations,
    uint64_t q8_payload_byte_size, uint64_t q8_block_count,
    uint64_t token_count, const int32_t *selected_ids, uint64_t top_k,
    float *output, uint64_t output_element_count);

#ifdef __cplusplus
}
#endif

#endif
