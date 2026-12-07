#ifndef LLMA_INKLLING_IQ2_XXS_Q8_K_RUNTIME_H
#define LLMA_INKLLING_IQ2_XXS_Q8_K_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    INKLING_GGML_TYPE_IQ2_XXS = 16,
    INKLING_IQ2_XXS_BLOCK_BYTES = 66,
    INKLING_Q8_K_BLOCK_BYTES = 292
};

int inkling_iq2_xxs_q8_k_row_dot(const void *iq2_row, const void *q8_blocks,
                                  uint64_t block_count, float *output);

int inkling_iq2_xxs_quantize_q8_k(const float *input, uint64_t element_count,
                                   void *output, uint64_t output_capacity);

typedef struct {
    uint32_t ggml_type_id;
    uint32_t rank;
    uint64_t dimensions[2];
    uint64_t tensor_byte_size;
    uint64_t first_row;
    uint64_t row_count;
    uint64_t payload_byte_size;
    const void *row_payload;
} inkling_iq2_xxs_tensor_range;

int inkling_iq2_xxs_project_range(const inkling_iq2_xxs_tensor_range *view,
                                   const void *q8_blocks, uint64_t q8_block_count,
                                   float *output);

#ifdef __cplusplus
}
#endif

#endif
