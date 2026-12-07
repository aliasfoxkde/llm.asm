#ifndef INKLING_IQ4_XS_RUNTIME_H
#define INKLING_IQ4_XS_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { INKLING_GGML_TYPE_IQ4_XS = 23, INKLING_IQ4_XS_BLOCK_BYTES = 136,
       INKLING_Q8_K_BLOCK_BYTES = 292 };

typedef struct {
    uint32_t ggml_type_id;
    uint32_t rank;
    uint64_t dimensions[2];
    uint64_t tensor_byte_size;
    uint64_t first_row;
    uint64_t row_count;
    uint64_t payload_byte_size;
    const void *row_payload;
} inkling_iq4_xs_tensor_range;

/* Project IQ4_XS rows against a caller-packed Q8_K activation. */
int inkling_iq4_xs_project_range(const inkling_iq4_xs_tensor_range *view,
                                  const void *q8_k_blocks,
                                  uint64_t q8_k_block_count, float *output);

#ifdef __cplusplus
}
#endif

#endif
