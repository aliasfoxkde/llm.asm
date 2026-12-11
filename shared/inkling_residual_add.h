#ifndef LLMA_INKLLING_RESIDUAL_ADD_H
#define LLMA_INKLLING_RESIDUAL_ADD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Add F32 residual operands. Input/output ranges must not overlap.
 * Output is unchanged on failure. Returns 0 on success, 1 for invalid
 * dimensions/pointers/overlap, 2 for allocation failure, 3 for non-finite
 * input or result. */
int inkling_residual_add_f32(const float *left, const float *right,
                             uint64_t element_count, float *output);

#ifdef __cplusplus
}
#endif

#endif
