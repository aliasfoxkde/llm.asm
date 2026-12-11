#ifndef LLMA_INKLLING_Q4_K_RUNTIME_H
#define LLMA_INKLLING_Q4_K_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { INKLING_GGML_TYPE_Q4_K = 12, INKLING_Q4_K_BLOCK_BYTES = 144 };

typedef struct {
    uint32_t ggml_type_id;
    uint32_t rank;
    uint64_t dimensions[2];
    uint64_t tensor_byte_size;
    uint64_t first_row;
    uint64_t row_count;
    uint64_t payload_byte_size;
    const void *row_payload;
} inkling_q4_k_tensor_range;

int inkling_q4_k_project_range(const inkling_q4_k_tensor_range *view,
                                const void *q8_blocks, uint64_t q8_block_count,
                                float *output);

#ifdef __cplusplus
}
#endif

#endif
