#include "inkling_router_normalize.h"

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

int inkling_router_normalize_f32(const float *weights, uint64_t row_count,
                                 uint64_t top_k, float epsilon,
                                 float *normalized_weights) {
    if (weights == NULL || normalized_weights == NULL || row_count == 0 ||
        top_k == 0 || row_count > SIZE_MAX / top_k ||
        row_count * top_k > SIZE_MAX / sizeof(float) ||
        !isfinite(epsilon) || epsilon <= 0.0f) {
        return 1;
    }
    const size_t bytes = (size_t) (row_count * top_k) * sizeof(float);
    if (ranges_overlap(weights, bytes, normalized_weights, bytes)) return 1;
    for (uint64_t i = 0; i < row_count * top_k; ++i) {
        if (!isfinite(weights[i]) || weights[i] < 0.0f) return 3;
    }

    float *temporary = (float *) malloc(bytes);
    if (temporary == NULL) return 2;
    for (uint64_t row = 0; row < row_count; ++row) {
        double sum = 0.0;
        const uint64_t start = row * top_k;
        for (uint64_t column = 0; column < top_k; ++column) {
            sum += (double) weights[start + column];
        }
        const float row_sum = (float) sum;
        const float denominator = row_sum * 1.0f + epsilon;
        for (uint64_t column = 0; column < top_k; ++column) {
            temporary[start + column] = weights[start + column] / denominator;
        }
    }
    memcpy(normalized_weights, temporary, bytes);
    free(temporary);
    return 0;
}
