#ifndef LLMA_INKLLING_MOE_DISPATCH_H
#define LLMA_INKLLING_MOE_DISPATCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t expert_id;
    uint64_t token_index;
    uint64_t selection_index;
    uint64_t output_slot;
    uint64_t output_element_offset;
} inkling_moe_route;

/* Group active routes by ascending expert ID. Within each expert group, the
 * order is the source ids tensor's token-major then selection-major order.
 * expert_ids is row-major [token_count, selection_count]; -1 is inactive. */
int inkling_moe_build_dispatch(const int32_t *expert_ids,
                                uint64_t expert_count,
                                uint64_t selection_count,
                                uint64_t token_count,
                                uint64_t output_width,
                                inkling_moe_route *routes,
                                uint64_t route_capacity,
                                uint64_t *group_offsets,
                                uint64_t group_offsets_capacity,
                                uint64_t *active_route_count,
                                uint64_t *inactive_route_count);

/* Scatter route results back to original output slots; inactive slots become
 * zero. routes must come from inkling_moe_build_dispatch. */
int inkling_moe_scatter_outputs(const inkling_moe_route *routes,
                                 uint64_t active_route_count,
                                 const float *route_outputs,
                                 uint64_t selection_count,
                                 uint64_t token_count,
                                 uint64_t output_width,
                                 float *output);

#ifdef __cplusplus
}
#endif

#endif
