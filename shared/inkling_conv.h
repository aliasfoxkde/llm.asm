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

typedef enum {
    INKLING_CONV_ATTN_K = 1,
    INKLING_CONV_ATTN_V = 2,
    INKLING_CONV_ATTN_POST = 3,
    INKLING_CONV_FFN_POST = 4
} inkling_conv_role;

/* A role-bound slice derived from validated per-layer channel dimensions. */
typedef struct {
    inkling_conv_role role;
    size_t kv_channels;
    size_t embedding_channels;
    size_t channel_offset;
    size_t channel_count;
    size_t history_len;
} inkling_conv_slice;

/* Returns 0 for a supported role and checked, non-overflowing dimensions. */
int inkling_conv_slice_init(inkling_conv_slice *slice, inkling_conv_role role,
                            size_t kv_channels, size_t embedding_channels,
                            size_t history_len);

/* Applies only if the descriptor still matches its role-derived geometry. */
int inkling_conv_apply_slice(inkling_r_state *state, size_t slot, size_t row,
                             const inkling_conv_slice *slice, size_t token_count,
                             size_t heads, const float *current,
                             const float *static_kernel, const float *dynamic_taps,
                             float *output);

/* Graph visit plus its state slice, derived from validated loop dimensions. */
typedef struct {
    size_t physical_layers;
    size_t loop_start;
    size_t loop_end;
    size_t passes;
    size_t physical_layer;
    size_t pass_index;
    size_t state_slot;
    int full_attention;
    inkling_conv_slice slice;
} inkling_conv_visit;

/* state_slot must match the pinned prelude/core/suffix visit mapping. */
int inkling_conv_visit_init(inkling_conv_visit *visit, size_t physical_layers,
                            size_t loop_start, size_t loop_end, size_t passes,
                            size_t physical_layer, size_t pass_index,
                            size_t state_slot, int full_attention,
                            inkling_conv_role role, size_t kv_channels,
                            size_t embedding_channels, size_t history_len);

/* Uses the state slot carried by the validated visit descriptor. */
int inkling_conv_apply_visit(inkling_r_state *state,
                             const inkling_conv_visit *visit, size_t row,
                             size_t token_count, size_t heads,
                             const float *current, const float *static_kernel,
                             const float *dynamic_taps, float *output);

#ifdef __cplusplus
}
#endif

#endif
