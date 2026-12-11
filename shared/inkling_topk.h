#ifndef LLMA_INKLLING_TOPK_H
#define LLMA_INKLLING_TOPK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Select descending top-k column indices for row-major F32 score rows.
 * Equal scores use the lower column index first. Input and output must not
 * overlap. Output is unchanged on failure. Returns 0 success, 1 invalid
 * arguments/overlap, 2 allocation failure, 3 non-finite score. */
int inkling_topk_f32(const float *scores, uint64_t row_count,
                     uint64_t column_count, uint64_t k, int32_t *indices);

#ifdef __cplusplus
}
#endif

#endif
