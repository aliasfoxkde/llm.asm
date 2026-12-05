#ifndef LLMA_INKLLING_CONV_H
#define LLMA_INKLLING_CONV_H

#include <stddef.h>

#include "inkling_state.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Apply Inkling's scalar short-convolution transition to one sequence row.
 * current/output are [token][channel], static_kernel is [channel][tap],
 * and dynamic_taps (when present) is [token][head][tap].
 */
int inkling_conv_apply(inkling_r_state *state, size_t slot, size_t row,
                       size_t channel_offset, size_t channels,
                       size_t history_len, size_t token_count,
                       size_t heads, const float *current,
                       const float *static_kernel,
                       const float *dynamic_taps, float *output);

#ifdef __cplusplus
}
#endif

#endif
