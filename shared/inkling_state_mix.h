#ifndef LLMA_INKLLING_STATE_MIX_H
#define LLMA_INKLLING_STATE_MIX_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compute source-ordered scaled query/state scores, stable softmax over states,
 * and the probability-weighted state mix. Stack is contiguous
 * [token][state][embedding], query is [embedding]. Output arrays are disjoint:
 * scores/probabilities are [token][state], mix is [token][embedding]. All
 * outputs are unchanged on failure. Returns 0 success, 1 invalid arguments,
 * 2 allocation failure, 3 non-finite input or arithmetic overflow.
 */
int inkling_state_mix_apply(const float *normalized_stack, const float *query,
                            uint64_t token_count, uint64_t state_count,
                            uint64_t embedding_width, float *scaled_scores,
                            float *probabilities, float *mixed_output);

/* Match the captured tinyBLAS K=2 weighted-state reduction: round each F32
 * product before adding. Requires exactly two states. */
int inkling_state_mix_apply_pairwise(const float *normalized_stack,
                                     const float *query, uint64_t token_count,
                                     uint64_t state_count,
                                     uint64_t embedding_width,
                                     float *scaled_scores, float *probabilities,
                                     float *mixed_output);

/* Report whether this process can safely dispatch the AVX2/FMA score kernel. */
int inkling_state_mix_avx2_available(void);

#ifdef __cplusplus
}
#endif

#endif
