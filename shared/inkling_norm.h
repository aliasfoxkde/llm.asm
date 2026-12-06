#ifndef LLMA_INKLLING_NORM_H
#define LLMA_INKLLING_NORM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Normalize each contiguous row with RMS epsilon, matching pinned ggml F32
 * behavior. Output is unchanged on any failure. */
int inkling_rms_norm_apply(const float *input, uint64_t row_count,
                           uint64_t row_width, float epsilon, float *output);

/* Multiply normalized activations by one shared learned F32 vector.
 * Output is unchanged on any failure. */
int inkling_norm_weight_apply(const float *normalized, const float *weight,
                              uint64_t element_count, uint64_t row_width,
                              float *output);

#ifdef __cplusplus
}
#endif

#endif
