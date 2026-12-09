#ifndef LLMA_INKLLING_MOE_AGGREGATE_H
#define LLMA_INKLLING_MOE_AGGREGATE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Multiply token/selection-major route outputs by their applied router weights
 * and reduce selections in ascending selection-position order. Expert IDs are
 * validated against expert_count; -1 slots are skipped. */
int inkling_moe_weighted_aggregate(const float *route_outputs,
    const float *applied_weights, const int32_t *expert_ids,
    uint64_t token_count, uint64_t selection_count, uint64_t expert_count,
    uint64_t output_width, float *output);

#ifdef __cplusplus
}
#endif

#endif
