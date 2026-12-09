#ifndef LLMA_INKLLING_ROUTER_GATHER_H
#define LLMA_INKLLING_ROUTER_GATHER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Gather row-major F32 probabilities at row-major I32 expert IDs.
 * Input/output ranges must not overlap. Output is unchanged on failure.
 * Returns 0 success, 1 invalid arguments/overlap, 2 allocation failure,
 * 3 non-finite probability, 4 out-of-range expert ID. */
int inkling_router_gather_f32(const float *probabilities,
                              const int32_t *expert_ids,
                              uint64_t row_count, uint64_t expert_count,
                              uint64_t top_k, float *gathered_weights);

#ifdef __cplusplus
}
#endif

#endif
