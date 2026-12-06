#ifndef LLMA_INKLLING_F32_MATVEC_H
#define LLMA_INKLLING_F32_MATVEC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compute a row-major F32 matrix [row_count][column_count] times a contiguous
 * F32 vector [column_count]. Output is staged and unchanged on failure.
 * Returns 0 success, 1 invalid arguments/size overflow, 2 allocation failure,
 * and 3 non-finite input or arithmetic overflow.
 */
int inkling_f32_matvec_apply(const float *matrix, const float *vector,
                             uint64_t row_count, uint64_t column_count,
                             float *output);

/* Report whether the AVX2/FMA row-dot helper can be safely dispatched. */
int inkling_f32_matvec_avx2_available(void);

#ifdef __cplusplus
}
#endif

#endif
