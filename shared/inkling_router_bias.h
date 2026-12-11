#ifndef LLMA_INKLLING_ROUTER_BIAS_H
#define LLMA_INKLLING_ROUTER_BIAS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Add one F32 bias value per score column to row-major probability rows.
 * Input and output ranges must not overlap; output is unchanged on failure.
 * Returns 0 success, 1 invalid arguments/overlap, 2 allocation failure,
 * 3 non-finite input or result. */
int inkling_router_bias_add_f32(const float *probabilities, const float *bias,
                                uint64_t row_count, uint64_t column_count,
                                float *biased_scores);

#ifdef __cplusplus
}
#endif

#endif
