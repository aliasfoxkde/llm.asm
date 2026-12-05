#ifndef LLMA_INKLLING_IQ4_NL_DISPATCH_H
#define LLMA_INKLLING_IQ4_NL_DISPATCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Execute a contiguous IQ4_NL expert tensor [input_width, output_width,
 * expert_count] for token-major activations [token, selection, input_width].
 * Expert ID -1 leaves that route's output slot zero. */
int inkling_iq4_nl_dispatch_project(const int32_t *expert_ids,
                                     uint64_t expert_count,
                                     uint64_t selection_count,
                                     uint64_t token_count,
                                     uint64_t input_width,
                                     uint64_t output_width,
                                     const void *weight_payload,
                                     uint64_t weight_payload_size,
                                     const float *activations,
                                     float *output,
                                     uint64_t *active_route_count,
                                     uint64_t *inactive_route_count);

#ifdef __cplusplus
}
#endif

#endif
