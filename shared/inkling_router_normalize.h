#ifndef LLMA_INKLLING_ROUTER_NORMALIZE_H
#define LLMA_INKLLING_ROUTER_NORMALIZE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Normalize each row in F32 using a sequential F64 sum, F32 epsilon add,
 * then F32 division. Output remains unchanged on failure. */
int inkling_router_normalize_f32(const float *weights, uint64_t row_count,
                                 uint64_t top_k, float epsilon,
                                 float *normalized_weights);

#ifdef __cplusplus
}
#endif

#endif
