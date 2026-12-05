#ifndef LLMA_INKLLING_Q5_K_RUNTIME_H
#define LLMA_INKLLING_Q5_K_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* GGML_TYPE_Q5_K in the pinned GGML source enum. */
enum { INKLING_GGML_TYPE_Q5_K = 13, INKLING_Q5_K_BLOCK_BYTES = 176 };

typedef struct {
    uint32_t ggml_type_id;
    uint32_t rank;
    uint64_t dimensions[2]; /* GGUF order: input width, output rows */
    uint64_t tensor_byte_size;
    uint64_t first_row;
    uint64_t row_count;
    uint64_t payload_byte_size;
    const void *row_payload;
} inkling_q5_k_tensor_range;

/*
 * Apply the baseline-safe Q5_K x Q8_K matvec to one bounded row range.
 * The model loader must validate the source GGUF/sidecar identity, descriptor,
 * and payload address before constructing this view. The call validates the
 * arithmetic layout and range contract; it does not parse GGUF or claim a full
 * Inkling runtime.
 *
 * q8_blocks contains dimensions[0]/256 packed Q8_K blocks. output has room for
 * row_count FP32 values. Returns zero on success, one on invalid input.
 */
int inkling_q5_k_project_range(const inkling_q5_k_tensor_range *view,
                               const void *q8_blocks, uint64_t q8_block_count,
                               float *output);

#ifdef __cplusplus
}
#endif

#endif
