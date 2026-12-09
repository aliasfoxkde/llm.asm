#ifndef LLMA_INKLLING_Q6_K_RUNTIME_H
#define LLMA_INKLLING_Q6_K_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { INKLING_GGML_TYPE_Q6_K = 14, INKLING_Q6_K_BLOCK_BYTES = 210 };

typedef struct {
    uint32_t ggml_type_id;
    uint32_t rank;
    uint64_t dimensions[2]; /* GGUF order: input width, output rows */
    uint64_t tensor_byte_size;
    uint64_t first_row;
    uint64_t row_count;
    uint64_t payload_byte_size;
    const void *row_payload;
} inkling_q6_k_tensor_range;

/* Project a bounded Q6_K row range against packed Q8_K activation blocks.
 * The caller must validate model/container identity before constructing view. */
int inkling_q6_k_project_range(const inkling_q6_k_tensor_range *view,
                                const void *q8_blocks, uint64_t q8_block_count,
                                float *output);

#ifdef __cplusplus
}
#endif

#endif
