#ifndef LLMA_INKLLING_BF16_GATHER_H
#define LLMA_INKLLING_BF16_GATHER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Gather token rows from a GGML [row_width, vocabulary_size] BF16 tensor and
 * widen each BF16 bit pattern exactly into row-major F32 output. Input spans
 * must be valid and disjoint from the output span. Returns 0 on success, 1
 * for invalid arguments, 2 for arithmetic/address overflow, or 3 for an ID
 * outside the vocabulary. */
int inkling_bf16_gather_rows(const uint16_t *tensor, uint64_t vocabulary_size,
                             uint64_t row_width, const uint32_t *token_ids,
                             uint64_t row_count, float *output);

#ifdef __cplusplus
}
#endif

#endif
