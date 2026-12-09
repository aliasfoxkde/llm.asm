#include "inkling_router_bias.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ranges_overlap(const void *left, size_t left_size,
                          const void *right, size_t right_size) {
    const uintptr_t left_start = (uintptr_t) left;
    const uintptr_t right_start = (uintptr_t) right;
    if (left_size > UINTPTR_MAX - left_start ||
        right_size > UINTPTR_MAX - right_start) {
        return 1;
    }
    return left_start < right_start + right_size &&
           right_start < left_start + left_size;
}

int inkling_router_bias_add_f32(const float *probabilities, const float *bias,
                                uint64_t row_count, uint64_t column_count,
                                float *biased_scores) {
    if (probabilities == NULL || bias == NULL || biased_scores == NULL ||
        row_count == 0 || column_count == 0 ||
        row_count > SIZE_MAX / column_count ||
        row_count * column_count > SIZE_MAX / sizeof(float) ||
        column_count > SIZE_MAX / sizeof(float)) {
        return 1;
    }
    const size_t score_bytes = (size_t) (row_count * column_count) * sizeof(float);
    const size_t bias_bytes = (size_t) column_count * sizeof(float);
    if (ranges_overlap(probabilities, score_bytes, biased_scores, score_bytes) ||
        ranges_overlap(bias, bias_bytes, biased_scores, score_bytes)) {
        return 1;
    }
    for (uint64_t i = 0; i < row_count * column_count; ++i) {
        if (!isfinite(probabilities[i])) return 3;
    }
    for (uint64_t i = 0; i < column_count; ++i) {
        if (!isfinite(bias[i])) return 3;
    }

    float *temporary = (float *) malloc(score_bytes);
    if (temporary == NULL) return 2;
    for (uint64_t row = 0; row < row_count; ++row) {
        for (uint64_t column = 0; column < column_count; ++column) {
            const uint64_t index = row * column_count + column;
            temporary[index] = probabilities[index] + bias[column];
            if (!isfinite(temporary[index])) {
                free(temporary);
                return 3;
            }
        }
    }
    memcpy(biased_scores, temporary, score_bytes);
    free(temporary);
    return 0;
}
