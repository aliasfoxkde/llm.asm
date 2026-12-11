#include "inkling_rcur_clip.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int inkling_rcur_clip_f32(const float *projection, uint64_t projection_count,
                          const float *scales, uint64_t scale_count,
                          uint64_t token_count, float threshold,
                          float *output, uint64_t output_count) {
    const uint64_t rows_per_token =
        (uint64_t)INKLING_RCUR_HEAD_COUNT * INKLING_RCUR_HEAD_WIDTH;
    if (!projection || !scales || !output || !token_count ||
        !isfinite(threshold) || threshold <= 0.0f ||
        token_count > UINT64_MAX / rows_per_token ||
        token_count * rows_per_token > SIZE_MAX / sizeof(float) ||
        projection_count != token_count * rows_per_token ||
        output_count != token_count * rows_per_token || scale_count != rows_per_token)
        return 1;

    const size_t staged_count = (size_t)(token_count * rows_per_token);
    float *staged = malloc(staged_count * sizeof(*staged));
    if (!staged)
        return 2;

    for (uint64_t token = 0; token < token_count; ++token) {
        for (uint64_t head = 0; head < INKLING_RCUR_HEAD_COUNT; ++head) {
            const uint64_t row_start =
                (token * INKLING_RCUR_HEAD_COUNT + head) * INKLING_RCUR_HEAD_WIDTH;
            double sum_squares = 0.0;
            for (uint64_t column = 0; column < INKLING_RCUR_HEAD_WIDTH; ++column) {
                const uint64_t index = row_start + column;
                const float activation = projection[index];
                const float scale = scales[head * INKLING_RCUR_HEAD_WIDTH + column];
                if (!isfinite(activation) || !isfinite(scale)) {
                    free(staged);
                    return 1;
                }
                const float scaled = activation * scale;
                if (!isfinite(scaled)) {
                    free(staged);
                    return 1;
                }
                sum_squares += (double)scaled * (double)scaled;
                staged[index] = scaled;
            }

            const float norm = (float)sqrt(sum_squares);
            const float denominator = fmaxf(norm, threshold);
            const float reciprocal = 1.0f / denominator;
            for (uint64_t column = 0; column < INKLING_RCUR_HEAD_WIDTH; ++column) {
                const uint64_t index = row_start + column;
                const float normalized = staged[index] * reciprocal;
                const float clipped = normalized * threshold;
                if (!isfinite(clipped)) {
                    free(staged);
                    return 1;
                }
                staged[index] = clipped;
            }
        }
    }

    memcpy(output, staged, staged_count * sizeof(*staged));
    free(staged);
    return 0;
}
