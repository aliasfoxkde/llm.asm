#ifndef LLMA_INKLLING_SIGMOID_H
#define LLMA_INKLLING_SIGMOID_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Apply the pinned GGML F32 sigmoid expression to each input. Input and output
 * may not overlap; output is unchanged on failure. Returns 0 success,
 * 1 invalid arguments/overlap, 2 allocation failure, 3 non-finite input. */
int inkling_sigmoid_f32_apply(const float *input, uint64_t count, float *output);

#ifdef __cplusplus
}
#endif

#endif
