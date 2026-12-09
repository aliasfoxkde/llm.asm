#ifndef LLMA_INKLLING_RCUR_CLIP_H
#define LLMA_INKLLING_RCUR_CLIP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    INKLING_RCUR_HEAD_COUNT = 24,
    INKLING_RCUR_HEAD_WIDTH = 16,
};

/* Apply learned per-head scales and source-ordered RMS clipping to token rows. */
int inkling_rcur_clip_f32(const float *projection, uint64_t projection_count,
                          const float *scales, uint64_t scale_count,
                          uint64_t token_count, float threshold,
                          float *output, uint64_t output_count);

#ifdef __cplusplus
}
#endif

#endif
