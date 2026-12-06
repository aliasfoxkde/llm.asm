#include "inkling_residual_add.h"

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

int inkling_residual_add_f32(const float *left, const float *right,
                             uint64_t element_count, float *output) {
    if (left == NULL || right == NULL || output == NULL || element_count == 0 ||
        element_count > SIZE_MAX / sizeof(float)) {
        return 1;
    }
    const size_t bytes = (size_t) element_count * sizeof(float);
    if (ranges_overlap(left, bytes, output, bytes) ||
        ranges_overlap(right, bytes, output, bytes)) {
        return 1;
    }
    for (uint64_t i = 0; i < element_count; ++i) {
        if (!isfinite(left[i]) || !isfinite(right[i])) return 3;
    }
    float *temporary = (float *) malloc(bytes);
    if (temporary == NULL) return 2;
    for (uint64_t i = 0; i < element_count; ++i) {
        temporary[i] = left[i] + right[i];
        if (!isfinite(temporary[i])) {
            free(temporary);
            return 3;
        }
    }
    memcpy(output, temporary, bytes);
    free(temporary);
    return 0;
}
